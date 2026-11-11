"""The freeze (step 8(c)): the answer key, written once as three fingerprinted files.

- results/key_main.json: the 85 main questions, the key the evaluation tunes and scores on;
- results/key_heldout.json: the 20 held-out questions, opened only by name (see key_loader.py), never used to choose a
  metric, k, keyword settings or a prompt;
- results/key_extension.json: the 45 extension questions, UNCHECKED (no whole-corpus check, no reading). If
  they are ever checked, a failure there is dropped, never replaced (no drafting after results exist).

Every question record is built from sealed inputs only: the sealed drafts (step 4 and replacement round 1), the
committed split, the frozen chunks and the confirm seal (step 8(b)). Nothing is typed in by hand, and every rule
is checked in code before any file is written; a failure is a STOP and writes nothing:

- each draft's span and core still sit at their recorded offsets in the frozen chunk (checked by their text);
- the step 3 checks, run again, give exactly the measures and flags the drafting log recorded, with no reject;
- every code flag has a person's reading, and none was read as a FAIL;
- a gold set (main chunk plus confirmed "also answers") is at most GOLD_LIMIT chunks; the one exception is the
  sealed exception (s023 at exactly 5);
- a question the joint reading failed is absent, and its replacement stands in its place and group;
- no plant id and no plant article appears in any file; every gold chunk exists in the frozen chunks.

What a record holds: id, PMCID, group, stratum (topic and article type), the main gold chunk, each other gold
chunk with the search routes that found it and the sheet that confirmed it, the question and its kept terms,
span and core as offsets with the SHA-256 of their text (never the text: it is passage text), the overlap
measures, the code flags with their readings, and the verdict source: whose judgement put it in the key.

Each file carries a fingerprint: SHA-256 of the chunk fingerprint and the file's serialised questions, so a key
is tied to the exact chunks its ids point into, and any edit to a record shows.
"""

# hashlib: the SHA-256 of span and core text, and each file's fingerprint
import hashlib

from navigator.answer_key import CHUNKS_FINGERPRINT
from navigator.answer_key.confirm_seal import GOLD_LIMIT
from navigator.records import serialise

GROUPS = ("main", "heldout", "extension")
EXPECTED = {"main": 85, "heldout": 20, "extension": 45}
FILE_NAMES = {group: f"key_{group}.json" for group in GROUPS}
VERDICT_SOURCES = {
    "joint_reading": "read at step 6: a first reading, a second reading, then the first reader's final verdict",
    "read_directly": "a step 7 replacement, read directly: a first reading, then a second",
    "checkers_pass": "not read by a person: ChatGPT and DeepSeek both PASS, the whole-corpus reviewer no flag",
    "unchecked": "extension: not checked (no whole-corpus check, no reading)",
}


class FreezeError(Exception):
    """A rule of the freeze failed; nothing is written."""


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint(questions: list[dict]) -> str:
    """SHA-256 of the chunk fingerprint and the questions, the same bytes on every machine."""
    return sha256_text(CHUNKS_FINGERPRINT + "\n" + serialise(questions))


def position(draft: dict, part: str, body: str) -> dict:
    """The span or core as offsets plus the SHA-256 of its text, after checking the text is still there."""
    piece = draft[part]
    if body[piece["start"] : piece["end"]] != piece["text"]:
        raise FreezeError(f"{draft['id']}: the {part} is not at its recorded offsets in the frozen chunk")
    return {"start": piece["start"], "end": piece["end"], "sha256": sha256_text(piece["text"])}


def verdict_of(item: str, group: str, seal: dict, replaced_by: dict[str, str]) -> dict:
    """Whose judgement put a question in the key, with the readings where they differed from the final."""
    joint = seal["verdicts"]["step6_joint_reading"]
    direct = seal["verdicts"]["round1_reading"]
    if group == "extension":
        if item in joint or item in direct:
            raise FreezeError(f"{item}: an extension question has a reading, so it is not unchecked")
        return {"source": "unchecked"}
    for source, readings in (("joint_reading", joint), ("read_directly", direct)):
        if item in readings:
            if readings[item]["final"] != "PASS":
                raise FreezeError(f"{item}: its final verdict is {readings[item]['final']}, yet it is in the key")
            extra = {k: v for k, v in readings[item].items() if k in ("first_reading", "second_reading")}
            return {"source": source, "final": "PASS"} | extra
    if item in replaced_by.values() or item in replaced_by:
        raise FreezeError(f"{item}: a replacement or replaced question has no reading")
    return {"source": "checkers_pass"}


def question_record(
    draft: dict,
    item: dict,
    group: str,
    chunks: dict[str, dict],
    seal: dict,
    rechecked: dict,
    logged: dict,
    replaced_by: dict[str, str],
) -> dict:
    """One frozen question. `item`: its sample or round entry (pmcid, stratum, replaces); `rechecked`: the step 3
    checks run again now; `logged`: the result the drafting log recorded for the sealed attempt."""
    item_id = draft["id"]
    chunk = chunks.get(draft["chunk_id"])
    if chunk is None or chunk["pmcid"] != item["pmcid"]:
        raise FreezeError(f"{item_id}: its chunk is missing from the frozen chunks or from another article")
    if rechecked["rejects"]:
        raise FreezeError(f"{item_id}: the step 3 checks now reject it: {rechecked['rejects']}")
    if rechecked["measures"] != logged["measures"] or rechecked["flags"] != logged["flags"]:
        raise FreezeError(f"{item_id}: the step 3 checks give other measures or flags than the drafting log")
    flags = []
    for flag in rechecked["flags"]:
        reading = seal["flag_readings"].get(item_id)
        if reading is None or reading["flag"] != flag["code"]:
            raise FreezeError(f"{item_id}: code flag {flag['code']} has no reading by a person")
        if reading["final"] != "fine":
            raise FreezeError(f"{item_id}: its flag was read as {reading['final']}, yet it is in the key")
        flags.append({"code": flag["code"], "detail": flag["detail"], "reading": reading["final"]})
    sides = seal["gold"].get(item_id, {"confirmed": [], "rejected": []})
    if group == "extension" and (sides["confirmed"] or sides["rejected"]):
        raise FreezeError(f"{item_id}: an extension question has whole-corpus decisions")
    also = [
        {"chunk_id": m["chunk_id"], "routes": m["routes"], "decided": m["decided"]}
        | ({"decision": m["decision"]} if "decision" in m else {})
        for m in sides["confirmed"]
    ]
    for extra in also:
        if extra["chunk_id"] not in chunks or extra["chunk_id"] == chunk["id"]:
            raise FreezeError(f"{item_id}: a confirmed chunk is missing from the frozen chunks or is the main one")
    size = 1 + len(also)
    exception = seal["gold_exception"]
    if size > seal["gold_limit"] and not (item_id == exception["item"] and size == exception["gold_size"]):
        raise FreezeError(f"{item_id}: a gold set of {size} chunks, over the limit of {seal['gold_limit']}")
    record = {
        "id": item_id,
        "pmcid": item["pmcid"],
        "group": group,
        "stratum": item["stratum"],
        "status": "UNCHECKED" if group == "extension" else "CHECKED",
        "gold_main": chunk["id"],
        "gold_also": sorted(also, key=lambda m: m["chunk_id"]),
        "gold_size": size,
        "question": draft["question"],
        "kept_terms": draft["kept_terms"],
        "span": position(draft, "span", chunk["body"]),
        "core": position(draft, "core", chunk["body"]),
        "measures": rechecked["measures"],
        "flags": flags,
        "verdict": verdict_of(item_id, group, seal, replaced_by),
    }
    if item.get("replaces"):
        record["replaces"] = item["replaces"]
    if size > GOLD_LIMIT:
        record["gold_exception"] = exception["covers"]
    return record


def build(
    groups: dict[str, list[str]],
    real_drafts: dict[str, dict],
    round_drafts: dict[str, dict],
    sample_items: dict[str, dict],
    round_items: dict[str, dict],
    chunks: dict[str, dict],
    seal: dict,
    confirm_seal_sha256: str,
    plant_ids: set[str],
    plant_pmcids: set[str],
    recheck,
    logged: dict[str, dict],
    expected: dict[str, int] = EXPECTED,
) -> dict[str, dict]:
    """The three key files by group. `recheck(draft)` runs the step 3 checks on a draft's frozen chunk."""
    replaced_by = {item["replaces"]: item_id for item_id, item in round_items.items()}
    for original, replacement in replaced_by.items():
        if seal["verdicts"]["step6_joint_reading"].get(original, {}).get("final") != "FAIL":
            raise FreezeError(f"{replacement} replaces {original}, which the joint reading did not fail")
        if round_items[replacement]["group"] not in groups or original not in groups[round_items[replacement]["group"]]:
            raise FreezeError(f"{replacement} is not in the group of the question it replaces")
    failed = {i for i, v in seal["verdicts"]["step6_joint_reading"].items() if v["final"] == "FAIL"}
    if failed - set(replaced_by):
        raise FreezeError(f"failed questions with no replacement: {sorted(failed - set(replaced_by))}")
    files = {}
    for group in GROUPS:
        questions = []
        for original in groups[group]:
            item_id = replaced_by.get(original, original)
            draft = round_drafts[item_id] if item_id in round_items else real_drafts[original]
            item = round_items[item_id] if item_id in round_items else sample_items[original]
            questions.append(
                question_record(draft, item, group, chunks, seal, recheck(draft), logged[item_id], replaced_by)
            )
        questions.sort(key=lambda q: q["id"])
        if len(questions) != expected[group]:
            raise FreezeError(f"{group}: {len(questions)} questions, not {expected[group]}")
        if {q["id"] for q in questions} & plant_ids or {q["pmcid"] for q in questions} & plant_pmcids:
            raise FreezeError(f"{group}: a plant id or a plant article appears in the key")
        files[group] = {
            "group": group,
            "status": "UNCHECKED" if group == "extension" else "CHECKED",
            "count": len(questions),
            "chunks_fingerprint": CHUNKS_FINGERPRINT,
            "confirm_seal_sha256": confirm_seal_sha256,
            "fingerprint": fingerprint(questions),
            "verdict_sources": {s: VERDICT_SOURCES[s] for s in sorted({q["verdict"]["source"] for q in questions})},
            "questions": questions,
        }
    ids = [q["id"] for f in files.values() for q in f["questions"]]
    if len(ids) != len(set(ids)):
        raise FreezeError("a question appears in more than one key file")
    return files
