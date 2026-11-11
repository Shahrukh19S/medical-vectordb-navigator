"""The outside checker's batches: every question to be judged, in sealed, shuffled, paste-ready messages.

An outside model (a different vendor from the drafter) gives each question a first verdict, PASS or FAIL with
one reason code, before a person makes the final call. This module builds what that model reads and checks
what it sends back:

1. ITEMS. The 105 real questions (main and held-out), the 10 deliberately flawed controls ("plants"), and 11
   real questions drawn a second time ("re-checks"), so the model's run-to-run agreement can be measured:
   126 items. Each gets a NEW random id (never one used by the whole-corpus check, so no item can be linked
   back to that earlier sheet), and a re-check copy never shares a batch with its original.
2. ORDER. A seeded shuffle with the secret salt, so where the plants sit cannot be worked out before the
   salt is published; cut into batches of 15 (the last one shorter).
3. MESSAGES. One file per batch: the fixed instructions, then the items, then the reply format. The person
   pastes one file into one fresh temporary chat. The instructions are hashed on their own as well.
4. SEAL. A committed record (ids never named, only counts and hashes) chained to the record before it, plus a
   salted hash of the private map (which id is which item, which are plants and re-checks, the reading-sample
   order), so the map cannot be changed after the replies arrive, yet reveals nothing until the salt is out.
5. REPLY CHECK. Each reply must hold one row per id, exactly once, with PASS (no reason) or FAIL (one code
   R1 to R9 and a note of at most 25 words). A malformed reply is reported problem by problem; nothing about
   which items are plants is ever printed.
"""

# hashlib: the SHA-256 of messages, instructions and the private map
import hashlib

# random.Random: the seeded draws (ids, re-checks, order, the reading sample)
import random

# re: reading the reply rows
import re

# string: the id alphabet
import string

from navigator.answer_key import KEY_DIR, RESULTS_DIR
from navigator.answer_key.bm25 import passage
from navigator.records import serialise

BATCH_DIR = KEY_DIR / "batches"
PRIVATE_FILE = BATCH_DIR / "private.json"
INSTRUCTIONS_FILE = BATCH_DIR / "instructions.txt"
REPLY_DIR = BATCH_DIR / "replies"
SEAL_FILE = RESULTS_DIR / "key_seal_batches.json"

BATCH_SIZE = 15  # items per message, fixed in the plan (126 items: 8 of 15 and a last one of 6)
RECHECKS = 11  # real questions sent twice, to measure the checker's run-to-run agreement
NOTE_MAX_WORDS = 25  # a FAIL note's length limit, from the instructions
SAMPLE_SHARE = 0.2  # share of PASS verdicts read by the person, in the sealed sample order
ID_LENGTH = 6

# The FAIL reasons, one code each; the person's final review uses the same codes, so verdicts compare code by code.
REASONS = {
    "R1": "SPAN_DOES_NOT_ANSWER",
    "R2": "NEEDS_OUTSIDE_KNOWLEDGE",
    "R3": "AMBIGUOUS",
    "R4": "NOT_STANDALONE",
    "R5": "GIVES_AWAY_ANSWER",
    "R6": "WRONG_FORM",
    "R7": "MEANING_CHANGED",
    "R8": "UNCLEAR_WORDING",
    "R9": "OTHER",
}

# The checker's instructions, as approved before any batch existed. Any change gives a new hash, and the pilot
# batch is then run again, so every verdict in the key was given under one fixed text.
INSTRUCTIONS = """You are checking evaluation questions for a search system. Each question was written from one passage
of a medical research article. You judge each question; you never answer it.

Rules:
1. No medical expertise is needed. Judge only what the passage says, never what you know about medicine.
2. Each item gives: an id, a question, the passage (a header line, then the body), and the answer span (the
   exact words of the passage marked as answering the question).
3. Verdict PASS only if ALL of these hold:
   - the answer span fully answers the question;
   - the passage alone is enough to answer it;
   - the question has one clear reading;
   - it makes sense without knowing which article it came from;
   - it does not give its answer away;
   - it is not a yes/no question;
   - it means what the passage says.
   Otherwise the verdict is FAIL.
4. If you are unsure, the verdict is FAIL.
5. Never rewrite or improve a question; only judge it.
6. Reply with one row per id, in the order given, none skipped.

FAIL reasons (give exactly one code, the main one):
R1 SPAN_DOES_NOT_ANSWER: the span does not answer the question, or only partly.
R2 NEEDS_OUTSIDE_KNOWLEDGE: answering needs knowledge the passage does not give.
R3 AMBIGUOUS: more than one reading, or more than one answer in the passage.
R4 NOT_STANDALONE: "this study" and the like, or no context to tell which study is meant.
R5 GIVES_AWAY_ANSWER: the question contains its own answer.
R6 WRONG_FORM: a yes/no question, or two questions at once.
R7 MEANING_CHANGED: the rewording no longer matches what the passage says.
R8 UNCLEAR_WORDING: the wording is hard to understand.
R9 OTHER: any other problem (the note must say what).

Reply format: a single code block, nothing else inside it, one row per item:
id | verdict | reason | note
- verdict is PASS or FAIL;
- for PASS, leave reason and note empty: k7q2mz | PASS | |
- for FAIL, reason is one code (R1 to R9) and the note says why in at most 25 words:
  k7q2mz | FAIL | R3 | the passage reports two different rates for this group
"""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_ids(count: int, salt: str, taken: set[str]) -> list[str]:
    """Distinct ids such as 'q4m8zt' from a salted generator of their own, none of them in `taken`."""
    rng = random.Random(f"batches-ids:{salt}")
    alphabet = string.ascii_lowercase + string.digits
    ids: list[str] = []
    while len(ids) < count:
        new = "".join(rng.choice(alphabet) for _ in range(ID_LENGTH))
        if new[0].isalpha() and new not in taken and new not in ids:
            ids.append(new)
    return ids


def draw_rechecks(real_ids: list[str], salt: str, split_seed: int) -> list[str]:
    """The real questions sent twice: a draw seeded from the split and the salt (verifiable once both are out)."""
    rng = random.Random(f"rechecks:{split_seed}:{salt}")
    return sorted(rng.sample(sorted(real_ids), RECHECKS))


def order_items(entries: list[dict], salt: str, size: int = BATCH_SIZE) -> tuple[list[dict], int]:
    """A seeded shuffle in which no re-check copy shares a batch with its original.

    Shuffles again with the next attempt number until the rule holds; the number of attempts is returned (and
    recorded), so a re-run reproduces the same order.
    """
    attempt = 0
    while True:
        attempt += 1
        rng = random.Random(f"batches-order:{salt}:{attempt}")
        order = sorted(entries, key=lambda e: e["id"])
        rng.shuffle(order)
        batch_of = {e["id"]: n // size for n, e in enumerate(order)}
        if all(batch_of[e["id"]] != batch_of[e["of"]] for e in order if e["kind"] == "recheck"):
            return order, attempt


def item_block(item_id: str, draft: dict, chunk: dict) -> str:
    """One item as the checker reads it: id, question, passage (header and body), answer span."""
    return "\n".join(
        [
            f"=== ITEM {item_id} ===",
            f"QUESTION: {draft['question']}",
            "PASSAGE:",
            passage(chunk),
            f"ANSWER SPAN: {draft['span']['text']}",
        ]
    )


def message(number: int, total: int, blocks: list[str], ids: list[str]) -> str:
    """One paste-ready message: the instructions, the items, and a closing line naming how many rows to send."""
    head = f"{INSTRUCTIONS}\nBATCH {number} of {total}: {len(blocks)} items.\n"
    tail = f"\nReply now with exactly {len(ids)} rows in one code block, in this order: {', '.join(ids)}.\n"
    return head + "\n" + "\n\n".join(blocks) + "\n" + tail


def build(
    real: list[dict],
    plants: list[dict],
    chunks: dict[str, dict],
    salt: str,
    split_seed: int,
    taken_ids: set[str],
) -> tuple[list[str], dict]:
    """The batch messages and the private map.

    `real`: the 105 checked real drafts; `plants`: the 10 controls; `taken_ids`: every id already used by the
    whole-corpus check. The private map names each id's item and kind; it is never printed.
    """
    rechecks = draw_rechecks([d["id"] for d in real], salt, split_seed)
    drafts_by_item = {d["id"]: d for d in real + plants}
    total = len(real) + len(plants) + len(rechecks)
    ids = new_ids(total, salt, taken_ids)
    # ids are handed out in a fixed listing order (real, plants, re-checks); the shuffle below decides positions
    entries = [{"item": d["id"], "kind": "real"} for d in real]
    entries += [{"item": d["id"], "kind": "plant"} for d in plants]
    for entry, item_id in zip(entries, ids, strict=False):
        entry["id"] = item_id
    first_id = {e["item"]: e["id"] for e in entries}
    for item, item_id in zip(rechecks, ids[len(entries) :], strict=True):
        entries.append({"item": item, "kind": "recheck", "id": item_id, "of": first_id[item]})
    order, attempts = order_items(entries, salt)
    batches = [order[n : n + BATCH_SIZE] for n in range(0, len(order), BATCH_SIZE)]
    messages = []
    for number, batch in enumerate(batches, start=1):
        blocks = [
            item_block(e["id"], drafts_by_item[e["item"]], chunks[drafts_by_item[e["item"]]["chunk_id"]]) for e in batch
        ]
        messages.append(message(number, len(batches), blocks, [e["id"] for e in batch]))
    # the reading sample: a sealed order over all ids; after the replies, PASS items are read in this order
    sample_order = sorted(e["id"] for e in order)
    random.Random(f"batches-sample:{salt}").shuffle(sample_order)
    private = {
        "items": {
            e["id"]: {
                "item": e["item"],
                "kind": e["kind"],
                "of": e.get("of"),
                "batch": n // BATCH_SIZE + 1,
                "position": n % BATCH_SIZE + 1,
            }
            for n, e in enumerate(order)
        },
        "batches": [[e["id"] for e in batch] for batch in batches],
        "rechecks": rechecks,
        "sample_order": sample_order,
        "order_attempts": attempts,
    }
    return messages, private


def seal_record(messages: list[str], private: dict, salt: str, previous_sha256: str, confirm_sha256: str) -> dict:
    """The committed record: counts and hashes only; which id is which stays behind the salted map hash."""
    kinds = [v["kind"] for v in private["items"].values()]
    return {
        "previous_sha256": previous_sha256,
        "confirm_sheet_sha256": confirm_sha256,
        "instructions_sha256": sha256_text(INSTRUCTIONS),
        "items": len(kinds),
        "items_by_kind": {
            "real": kinds.count("real"),
            "plant": kinds.count("plant"),
            "recheck": kinds.count("recheck"),
        },
        "batch_size": BATCH_SIZE,
        "batches": [
            {"number": n, "items": len(ids), "message_sha256": sha256_text(text)}
            for n, (ids, text) in enumerate(zip(private["batches"], messages, strict=True), start=1)
        ],
        "private_map_salted_sha256": sha256_text(salt + " " + serialise(private)),
        "order_attempts": private["order_attempts"],
        "rules": {
            "ids": f"{ID_LENGTH} characters from a salted generator, none used by the whole-corpus check",
            "rechecks": f"{RECHECKS} real questions, seeded from the split seed and the salt; never a plant",
            "order": "seeded shuffle with the salt; a re-check copy never shares a batch with its original",
            "reading_sample": (
                f"every FAIL; the first {SAMPLE_SHARE:.0%} of PASS items in the sealed sample order (every PASS if "
                "the checker caught fewer than 8 of the 10 controls); every re-check pair whose verdicts disagree"
            ),
        },
    }


ROW = re.compile(r"^\s*\|?\s*([a-z][a-z0-9]{5})\s*\|\s*([A-Za-z]+)\s*\|\s*([^|]*?)\s*\|\s*(.*?)\s*\|?\s*$")


def parse_reply(text: str) -> list[dict]:
    """Every row that starts with an id-shaped token; the header line and table rules are skipped."""
    rows = []
    for line in text.splitlines():
        match = ROW.match(line)
        if match:
            item_id, verdict, reason, note = match.groups()
            rows.append({"id": item_id, "verdict": verdict, "reason": reason.strip(), "note": note.strip()})
    return rows


def validate_reply(text: str, expected_ids: list[str]) -> dict:
    """The reply's rows checked against the batch: every rule, every problem listed; verdict counts if valid."""
    rows = parse_reply(text)
    problems: list[str] = []
    seen: dict[str, int] = {}
    for row in rows:
        seen[row["id"]] = seen.get(row["id"], 0) + 1
    for item_id in expected_ids:
        if item_id not in seen:
            problems.append(f"{item_id}: missing")
        elif seen[item_id] > 1:
            problems.append(f"{item_id}: {seen[item_id]} rows, expected 1")
    problems += [f"{item_id}: not in this batch" for item_id in seen if item_id not in expected_ids]
    for row in rows:
        item_id, verdict, reason, note = row["id"], row["verdict"], row["reason"], row["note"]
        if verdict not in ("PASS", "FAIL"):
            problems.append(f"{item_id}: verdict {verdict!r}, expected PASS or FAIL")
        elif verdict == "PASS" and (reason or note):
            problems.append(f"{item_id}: PASS with a reason or note")
        elif verdict == "FAIL":
            code = reason.split()[0] if reason else ""
            if code not in REASONS:
                problems.append(f"{item_id}: FAIL reason {reason!r}, expected one of R1 to R9")
            elif reason != code and reason != f"{code} {REASONS[code]}":
                problems.append(f"{item_id}: FAIL reason {reason!r} is not one code")
            if not note:
                problems.append(f"{item_id}: FAIL without a note")
            elif len(note.split()) > NOTE_MAX_WORDS:
                problems.append(f"{item_id}: note of {len(note.split())} words, at most {NOTE_MAX_WORDS}")
    in_order = [row["id"] for row in rows if row["id"] in expected_ids] == expected_ids
    counts = {"PASS": sum(r["verdict"] == "PASS" for r in rows), "FAIL": sum(r["verdict"] == "FAIL" for r in rows)}
    return {"problems": problems, "rows": len(rows), "counts": counts, "in_order": in_order}
