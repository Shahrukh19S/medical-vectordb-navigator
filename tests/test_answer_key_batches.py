"""Tests for the checker batches (navigator/answer_key/batches.py), on synthetic drafts only.

What they prove: the item mix (105 real + 10 controls + 11 re-checks = 126), ids never reused from the earlier
check, a re-check copy never in its original's batch, batch sizes, a reproducible order that depends on the
salt, messages that never name an item's kind, a sealed record with no ids in it, and every reply rule.
"""

# json: the sealed record, searched as text for ids that must not be in it
import json

from navigator.answer_key import batches

SALT = "test-salt"
SPLIT_SEED = 12345


def synthetic():
    """105 real drafts, 10 control drafts and their chunks; text that names nothing about kind."""
    chunks, real, plants = {}, [], []
    for n in range(115):
        chunk_id = f"PMC{n:04d}#c1"
        chunks[chunk_id] = {"header": f"Title {n} | Results", "body": f"Body sentence {n} with value {n}."}
        draft = {
            "id": f"s{n:03d}" if n < 105 else f"p{n - 105}",
            "chunk_id": chunk_id,
            "question": f"What value is reported in study {n}?",
            "span": {"text": f"value {n}"},
        }
        (real if n < 105 else plants).append(draft)
    return real, plants, chunks


def build(salt: str = SALT, taken=frozenset()):
    real, plants, chunks = synthetic()
    return batches.build(real, plants, chunks, salt, SPLIT_SEED, set(taken))


def test_item_mix_and_batch_sizes():
    messages, private = build()
    kinds = [v["kind"] for v in private["items"].values()]
    assert (kinds.count("real"), kinds.count("plant"), kinds.count("recheck")) == (105, 10, 11)
    assert [len(b) for b in private["batches"]] == [15] * 8 + [6]
    assert len(messages) == 9
    rechecked = {v["item"] for v in private["items"].values() if v["kind"] == "recheck"}
    assert len(rechecked) == 11 and all(item.startswith("s") for item in rechecked)  # never a control


def test_ids_are_new_and_distinct():
    taken = set(batches.new_ids(126, SALT, set()))  # the ids this salt would give first, now all "taken"
    _, private = build(taken=taken)
    ids = list(private["items"])
    assert len(set(ids)) == 126
    assert not set(ids) & taken


def test_recheck_never_shares_a_batch_with_its_original():
    for salt in ["a", "b", "c", "d", "e"]:
        _, private = build(salt=salt)
        items = private["items"]
        for info in items.values():
            if info["kind"] == "recheck":
                assert items[info["of"]]["item"] == info["item"]
                assert items[info["of"]]["batch"] != info["batch"]


def test_order_reproducible_and_salt_dependent():
    assert build() == build()
    assert build()[1]["batches"] != build(salt="other")[1]["batches"]


def test_messages_hold_instructions_and_name_no_kind():
    messages, private = build()
    for text, ids in zip(messages, private["batches"], strict=True):
        assert text.startswith(batches.INSTRUCTIONS)
        for item_id in ids:
            assert f"=== ITEM {item_id} ===" in text
        lowered = text.lower()
        assert "plant" not in lowered and "recheck" not in lowered and "control" not in lowered


def test_seal_record_holds_no_ids_and_locks_the_map():
    messages, private = build()
    record = batches.seal_record(messages, private, SALT, "prev", "sheet")
    text = json.dumps(record)
    assert record["items_by_kind"] == {"real": 105, "plant": 10, "recheck": 11}
    assert not any(item_id in text for item_id in private["items"])
    assert "s000" not in text and "p0" not in text
    changed = json.loads(json.dumps(private))
    changed["sample_order"].reverse()
    other = batches.seal_record(messages, changed, SALT, "prev", "sheet")
    assert other["private_map_salted_sha256"] != record["private_map_salted_sha256"]


IDS = ["abc123", "bcd234", "cde345"]


def reply(*rows: str) -> str:
    return "```\nid | verdict | reason | note\n" + "\n".join(rows) + "\n```\n"


def test_valid_reply_plain_and_table_forms():
    plain = reply("abc123 | PASS | |", "bcd234 | FAIL | R3 | two rates are given", "cde345 | FAIL | R9 OTHER | odd")
    result = batches.validate_reply(plain, IDS)
    assert result["problems"] == [] and result["counts"] == {"PASS": 1, "FAIL": 2} and result["in_order"]
    lines = ["| id | verdict | reason | note |", "|---|---|---|---|", "| abc123 | PASS | | |"]
    lines += ["| cde345 | PASS | | |", "| bcd234 | FAIL | R1 | partial answer |"]
    table = "\n".join(lines)
    result = batches.validate_reply(table, IDS)
    assert result["problems"] == [] and not result["in_order"]


def test_reply_problems_each_caught():
    cases = {
        "missing": reply("abc123 | PASS | |", "bcd234 | PASS | |"),
        "2 rows": reply("abc123 | PASS | |", "abc123 | PASS | |", "bcd234 | PASS | |", "cde345 | PASS | |"),
        "not in this batch": reply("abc123 | PASS | |", "bcd234 | PASS | |", "cde345 | PASS | |", "zzz999 | PASS | |"),
        "PASS with a reason": reply("abc123 | PASS | R1 |", "bcd234 | PASS | |", "cde345 | PASS | |"),
        "expected one of R1 to R9": reply("abc123 | FAIL | R10 | x", "bcd234 | PASS | |", "cde345 | PASS | |"),
        "not one code": reply("abc123 | FAIL | R1 R3 | x", "bcd234 | PASS | |", "cde345 | PASS | |"),
        "without a note": reply("abc123 | FAIL | R2 |", "bcd234 | PASS | |", "cde345 | PASS | |"),
        "26 words": reply("abc123 | FAIL | R8 | " + "word " * 26, "bcd234 | PASS | |", "cde345 | PASS | |"),
        "expected PASS or FAIL": reply("abc123 | MAYBE | |", "bcd234 | PASS | |", "cde345 | PASS | |"),
    }
    for expected, text in cases.items():
        problems = batches.validate_reply(text, IDS)["problems"]
        assert any(expected in p for p in problems), (expected, problems)


def test_note_at_the_limit_passes():
    text = reply("abc123 | FAIL | R8 | " + "word " * 25, "bcd234 | PASS | |", "cde345 | PASS | |")
    assert batches.validate_reply(text, IDS)["problems"] == []
