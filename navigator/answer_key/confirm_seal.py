"""The confirm seal (step 8(b)): every human decision the answer key rests on, sealed BEFORE the freeze reads it.

The decisions themselves live in git-ignored files, because they sit beside passage text (the confirm sheets
quote passages; the notes quote and paraphrase them):

- step 5's confirm sheet: which "also answers" marks were CONFIRMED or REJECTED (57 / 3);
- round 1's confirm sheet: the same for the step 7 replacements (1 / 0);
- step 6's decisions: the joint reading of 31 real questions (a first reading, a second reading, then the
  first reader's final verdict);
- round 1's decisions: the direct reading of the 3 replacements, with one chunk ADDED to a gold set at that
  reading although the reviewer had not marked it (the same answer, stated in another section);
- the flag readings: a person's reading of every code flag.

A key built from files nobody can see could be changed after the fact without trace. So this record, which IS
committed, holds the SHA-256 of each of those files and every decision in them as ids and codes only: per real
question, the confirmed and rejected chunk ids (with the sheet that decided each, and the search routes that
found it), the final verdict and R code, and the first verdict wherever it differed from the final. No passage
text and no notes. The freeze then reads this record, never the private files, and re-checks their hashes.

The too-generic limit (a gold set of at most GOLD_LIMIT chunks) and its one recorded exception (s023 at exactly
5, kept by a person's decision after the limit was fixed) are written here as data, so the freeze enforces
both from the sealed record.
"""

# hashlib: the SHA-256 of each private decisions file
import hashlib

GOLD_LIMIT = 4  # "too generic": a gold set over 4 chunks (main plus 3 others) is replaced (pre-registered)
GOLD_EXCEPTION = {"item": "s023", "gold_size": 5, "covers": "gold-set size only"}  # the one recorded exception
VERDICTS = ("PASS", "FAIL")
SOURCES = ("step5_sheet", "round1_sheet", "added_at_reading")
# the private reading files name their two reading columns this way; the files are never edited, because a
# committed seal holds their hash, so the record gives the columns neutral names instead
READING_COLUMNS = {"first_reading": "creator_first", "second_reading": "claude_read"}


class ConfirmSealError(Exception):
    """The decisions are incomplete or inconsistent; nothing is sealed."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verdict_word(text: str) -> str:
    """The verdict a reader gave, without its reasons: 'FAIL R3' -> 'FAIL', 'PASS (leaning)' -> 'PASS'."""
    return text.split()[0].upper() if text and text.strip() else ""


def verdict_rows(rows: list[dict], expected_items: list[str], what: str) -> dict[str, dict]:
    """Each item's final verdict and R code; the first and second readings only where either differs.

    `rows` must hold every expected item exactly once, each final PASS or FAIL, a FAIL with a code.
    """
    items = [row["item"] for row in rows]
    if sorted(items) != sorted(expected_items) or len(set(items)) != len(items):
        raise ConfirmSealError(f"{what}: the rows do not hold each expected item exactly once")
    result = {}
    for row in rows:
        final = row["final"]
        if final not in VERDICTS or (final == "FAIL") != bool(row.get("code")):
            raise ConfirmSealError(f"{what}: {row['item']} has final {final!r} with code {row.get('code')!r}")
        entry = {"final": final, "code": row.get("code", "")}
        readings = {name: row[column] for name, column in READING_COLUMNS.items()}
        if any(verdict_word(r) != final for r in readings.values()):
            entry |= {key: verdict_word(value) for key, value in readings.items()}
        result[row["item"]] = entry
    return result


def sheet_decisions(decisions: list[dict], mapping: dict, source: str) -> dict[str, dict]:
    """Per item, the confirmed and rejected chunks of one complete sheet (decisions from confirm.check)."""
    gold: dict[str, dict] = {}
    for decision in decisions:
        entry = mapping[decision["id"]]
        candidate = entry["candidates"][decision["label"]]
        mark = {"chunk_id": candidate["chunk_id"], "label": decision["label"], "routes": candidate["routes"]}
        mark |= {"opaque_id": decision["id"], "decided": source}
        side = "confirmed" if decision["decision"] == "CONFIRM" else "rejected"
        gold.setdefault(entry["item"], {"confirmed": [], "rejected": []})[side].append(mark)
    return gold


def added_at_reading(rows: list[dict], mapping: dict, gold: dict[str, dict]) -> int:
    """Fold the chunks added at the replacement reading into `gold`; returns how many.

    Each addition names its candidate (opaque id + label); the chunk id it states must be that candidate's, and
    it must not already be on a sheet for that item.
    """
    added = 0
    for row in rows:
        for addition in row.get("gold_add") or []:
            entry = mapping[addition["opaque"]]
            if entry["item"] != row["item"]:
                raise ConfirmSealError(f"{row['item']}: its addition names another item's candidate")
            candidate = entry["candidates"][addition["label"]]
            if candidate["chunk_id"] != addition["chunk_id"]:
                raise ConfirmSealError(f"{row['item']}: the added chunk id is not candidate {addition['label']}")
            item_gold = gold.setdefault(row["item"], {"confirmed": [], "rejected": []})
            if any(m["chunk_id"] == candidate["chunk_id"] for side in item_gold.values() for m in side):
                raise ConfirmSealError(f"{row['item']}: the added chunk was already decided on a sheet")
            item_gold["confirmed"].append(
                {
                    "chunk_id": candidate["chunk_id"],
                    "label": addition["label"],
                    "routes": candidate["routes"],
                    "opaque_id": addition["opaque"],
                    "decided": "added_at_reading",
                }
            )
            added += 1
    return added


def build(
    previous_sha256: str,
    inputs_sha256: dict[str, str],
    sheets: list[tuple[str, list[dict], dict]],
    review_rows: list[dict],
    reading_set: list[str],
    round_rows: list[dict],
    round_items: list[str],
    round_mapping: dict,
    flag_rows: list[dict],
) -> dict:
    """The confirm seal record. `sheets`: [(source, decisions, opaque-id map)] for each complete confirm sheet."""
    gold: dict[str, dict] = {}
    counts = {}
    for source, decisions, mapping in sheets:
        for item, sides in sheet_decisions(decisions, mapping, source).items():
            if item.startswith("p"):
                raise ConfirmSealError(f"a plant ({item}) has a decided mark: plants never reach the key")
            target = gold.setdefault(item, {"confirmed": [], "rejected": []})
            for side in ("confirmed", "rejected"):
                target[side] += sides[side]
        counts[source] = {d: sum(x["decision"] == d for x in decisions) for d in ("CONFIRM", "REJECT")}
    counts["added_at_reading"] = added_at_reading(round_rows, round_mapping, gold)
    for sides in gold.values():
        for side in sides.values():
            side.sort(key=lambda m: m["chunk_id"])
    sizes = {item: 1 + len(sides["confirmed"]) for item, sides in gold.items()}
    flags = {}
    for row in flag_rows:
        if row["final"] != "fine" and not row["final"].startswith("FAIL"):
            raise ConfirmSealError(f"flag reading of {row['item']}: final {row['final']!r} is neither fine nor FAIL")
        flags[row["item"]] = {"flag": row["flag"], "detail": row["detail"], "final": row["final"]}
    return {
        "previous_sha256": previous_sha256,
        "inputs_sha256": inputs_sha256,
        "counts": counts,
        "gold": dict(sorted(gold.items())),
        "gold_sizes_over_limit": {item: size for item, size in sorted(sizes.items()) if size > GOLD_LIMIT},
        "gold_limit": GOLD_LIMIT,
        "gold_exception": GOLD_EXCEPTION,
        "verdicts": {
            "step6_joint_reading": verdict_rows(review_rows, reading_set, "step 6 decisions"),
            "round1_reading": verdict_rows(round_rows, round_items, "round 1 decisions"),
        },
        "flag_readings": dict(sorted(flags.items())),
    }
